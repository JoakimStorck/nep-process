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
| 21.1 | Förlagan med mått, blått modell och grått konvention | bild | `docs/djurets-forlaga.svg` ur `djurets_forlaga.py` (finns i huvudträdet, ritad efter 0380) | ritad: `figure-scripts/21-1-forlagan.py` (förlagans former i bokens stil; modellens storheter gröna) |
| 21.2 | Varianterna: storlek, hull, vapen, skelett och det hypotetiska benlängdsdraget | bild | `docs/djurens-varianter.svg` | finns (se motsägelse om fettets spann nedan) |
| 21.3 | Måtten mot massan, log–log: munnen, räckvidden, höften, steget, bålen och travfarten över 0,2–4 kg, med källornas datafönster | diagram | `djurets_forlaga.kropp`, `phenotype.py` | går att göra |
| 21.4 | Pontzers höfthöjd: de sju däggdjuren och regressionen, med modellens massintervall | diagram | `refs/pontzer-2007.pdf` tabell 1 (råtta 0,20 kg / 4,9 cm, katt 4,0 / 22, get 23 / 42,9, hund 26,3 / 39,0, ren 73,5 / 98,8 och fler hundar) | ritad: `figure-scripts/21-4-pontzers-hofthojd.py`, talen i `figure-data/pontzer-2007.csv` |
| 21.5 | Tre farter i samma skala: travfarten (m/s), marschfarten (dygnsmedel), bansträckan och den uppmätta förflyttningen med timtick | diagram | `phenotype.fardfart_m_min`, `AgentParams.v_travel_ref`, `forage_path_rate`, `runs/p0392/t92_s*.txt` | ritad: `figure-scripts/21-5-tre-farter.py`, frönas medianer i `figure-data/p0392-forflyttning.csv` |
| 21.6 | Två vågräta räckvidder: betesytans kapsel (4·kroppsdjup) mot ätplatsens sektor (r_n, ±10°) ovanifrån | schema | `Agent._svept_yta`, `phenotype.atplats_yta_m2` | måste ritas |
| 21.7 | Halsen följer benen: betande hållning med huk 0,8·h och huvudet −65°, och med benfaktor 0,6 / 1,0 / 1,3 | schema | `djurets_forlaga.hallning(k, "bete")` | går att göra (finns delvis i varianterna) |
| 21.8 | Giraffen, elanden och "elaffen": hjärtats höjd och vänsterkammarens kostnad | schema | `refs/seymour-2025.txt` fig. 1–2 | ritad: `figure-scripts/21-8-elaffen.py`, (b) omräknad ur artikelns modell |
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


---

# Kapitel 21 (djurets form): källunderlag för fördjupningen

*Källpass 6 december 2026. Kapitlet: `book/chapters/21-animal-form.tex`
(277 rader, läget vid 0424). Underlag: `book/material/21-animal-form.md`,
`docs/djurens-anatomi.md`. Arbetsfiler: `k21/` (cr = Crossref-poster,
oa = OpenAlex-poster, pdf, txt = textlager ur nya pdf:er, reftxt = textlager
ur pdf:er som redan låg i `refs/`, `dl/abstracts.txt` = sammanfattningarna,
`hamtlogg.tsv` = varje hämtförsök med http-kod).*

Läsnivåerna inom hakparentes efter varje påstående:
[läst i fulltext], [läst sammanfattningen], [bara bibliografiskt belagd],
[egen räkning], [andra hand], [ej verifierat mot källan].

**Om det tidigare, avbrutna försöket.** `k21/` innehöll Crossref- och
OpenAlex-poster, textlager ur projektets egna pdf:er och fem hämtade pdf:er.
Det gamla hämtskriptet (`bin/dl.sh`) hade ett webbläsarliknande klientnamn
("Mozilla/5.0 … kallpass/1.0"). Jag har därför prövat de fem filerna i
stället för att lita på dem: de fyra bokskanningarna har samma md5 som
Internet Archives egna, obegränsade filer enligt arkivets metadata-API, och
PLOS-filen hämtades om med generiskt klientnamn och gav samma md5. Ingen fil
i `k21/` kommer från Wayback, speglar eller liknande; alla fem används. Allt
jag hämtat själv har gått med klientnamnet `kallpass/1.0 (bibliographic
check)` (`bin/dl2.sh`), en begäran per fil, och spärrar är noterade och
lämnade (listan sist).

---

## 1. Allometri och likformighet

**Galilei.** I Andra dagen av *Två nya vetenskaper* drar Salviati slutsatsen
att det är omöjligt att bygga upp benstommen hos människor, hästar eller
andra djur så att den håller om djuren förstoras enormt; det går bara med
hårdare material eller genom att förstora benen "thus changing their shape
until the form and appearance of the animals suggest a monstrosity"
(Crew & de Salvios översättning 1914, s. 130) [läst i fulltext]. På s. 131
står teckningen av ett ben förlängt tre gånger och förtjockat tills det gör
samma tjänst, och satsen att en liten hund troligen kan bära två eller tre
hundar av sin storlek på ryggen medan en häst inte kan bära en enda
[läst i fulltext]. S. 131–132: valen klarar sig därför att vattnet tar
tyngden [läst i fulltext]. (`galilei-1638`; originalet 1638, läst i
översättningen 1914.)

**Haldane.** Essän "On Being the Right Size" står på s. 18–26 i *Possible
Worlds and Other Essays* (London: Chatto & Windus, 1927) [läst i fulltext;
sidorna ur sidhuvudena och innehållsförteckningen]. Att den först trycktes
1926 har jag inte belagt: förordet säger bara att essäerna stått i bland
annat Harper's Magazine, utan år per essä [läst i fulltext]. Ur essän:
- "For every type of animal there is a most convenient size, and a large
  change in size inevitably carries with it a change of form" (s. 18)
  [läst i fulltext].
- Jätten på sextio fot: tio gånger så hög, bred och tjock ger tusen gånger
  vikten men bara hundra gånger benens tvärsnitt, så varje kvadrattum ben
  bär tio gånger lasten (s. 18) [läst i fulltext].
- Gasellen som ska bli stor måste antingen få korta tjocka ben som
  noshörningen eller pressa ihop kroppen och sträcka ut benen snett som
  giraffen (s. 19) [läst i fulltext].
- Ytan mot volymen: delar man ett djurs längd, bredd och höjd med tio blir
  vikten en tusendel men ytan en hundradel; "a man is killed, a horse
  splashes" (s. 19) [läst i fulltext]. Värmen: fem tusen möss väger som en
  människa, och deras sammanlagda yta och födobehov är omkring sjutton
  gånger människans; en mus äter omkring en fjärdedel av sin vikt per dygn
  (s. 23) [läst i fulltext]. Detta är
  källan till materialets "[allmän kunskap — källa behövs]" om ytan och
  volymen (21.1).

**Thompson.** *On Growth and Form* (1917), kapitel II "On Magnitude":
skalans verkan "constitutes what is known as the principle of similitude,
or of dynamical similarity" (s. 17) [läst i fulltext]; Galilei som den
som först lade fram principen (s. 19) [läst i fulltext]; benets och
muskelns styrka går som tvärsnittet medan vikten går som kuben, och
elefantens ben "already shewing signs of a tendency to disproportionate
thickness" (s. 21) [läst i fulltext]; valens täthet är "very nearly"
vattnets (s. 21) [läst i fulltext]; Froudes lag om motsvarande farter,
farten som kvadratroten ur längden, härledd för fisken och fartyget (s. 22)
[läst i fulltext]. Transformationsgallren (öppningsbilden, rad 4) står i
kapitel XVII, "On the Theory of Transformations, or the Comparison of
Related Forms", som börjar på s. 719 [läst i fulltext: kapitelrubriken och
sidhuvudena 720–721].

**Huxley.** *Problems of Relative Growth* (1932): "The expression y = bx^k
I shall refer to as the simple heterogony formula" (kap. I § 3, s. 13)
[läst i fulltext; exponenten är oläslig i textlagret på just den raden men
står som "y = bx^k" i bildtexten till fig. 1, s. 5]. Huxley
använder alltså ordet *heterogony* 1932, inte allometri. Termen allometri
föreslogs enligt titeln i Huxley & Teissier 1936, "Terminology of Relative
Growth", Nature 137: 780–781 [bara bibliografiskt belagd; texten inte läst].

**McMahon 1973** (finns: `refs/inkommande/mcmahon-1973.pdf`). Elastiska
kriterier (knäckning av en pelare, nedböjning av en gren) ger längd
proportionell mot diametern upphöjd till 2/3 (s. 1201–1202) [läst i
fulltext]. Artikeln prövar regeln på 576 träd (fig. 2) och för sedan över
den på djur: "Just as trees must assume thicker proportions with increasing
size, so must animals adjust their shape with scale" (s. 1202) [läst i
fulltext]. Av l ∝ d^(2/3) och M ∝ l·d² följer l ∝ M^(1/4) och d ∝ M^(3/8)
[egen räkning]. Fortsättningen för fyrfotadjur är McMahon 1975 (J. Appl.
Physiol.): elastisk likformighet ger enligt sammanfattningen den bästa
överensstämmelsen med publicerade kropps- och benproportioner och den bästa
förutsägelsen av stegfrekvens och steglängd vid övergången trav–galopp, från
möss till hästar [läst sammanfattningen] (`mcmahon-1975`).

**Mätningarna gick emot McMahon utom hos hovdjuren.**
- Alexander m.fl. 1979: 37 arter över nästan hela storleksspannet; benens
  längder ∝ M^0,35 och diametrar ∝ M^0,36, utom hos Bovidae där längdernas
  exponenter ligger mycket närmare McMahons 0,25 [läst sammanfattningen]
  (`alexander-1979`, finns). Materialets "M^0,31–0,35" står inte i
  sammanfattningen [ej verifierat mot källan].
- Silva 1998: 1 733 skattningar av kroppslängd; exponenten 0,359 stämmer
  bättre med geometrisk likformighet (0,333) än elastisk (0,250), men
  sambandet är inte linjärt och skiljer sig mellan marina och landlevande,
  flygande och icke flygande [läst sammanfattningen] (`silva-1998`, finns).
- Garland 1983 (maxfarten, nedan) drar samma slutsats ur farterna:
  McMahons modell "is therefore not supported by the available data on
  maximal running speeds" (s. 157) [läst i fulltext].
- Campione & Evans 2012: 200 däggdjurs- och 47 reptilarter med vägd
  levandevikt; omkretsen hos överarmsben plus lårben mot massan är samma
  samband hos däggdjur och reptiler trots olika hållning (sammanfattningen
  s. 1; tabell 1, raden CH+F mot BM, däggdjur: lutning 2,807, n = 200,
  R² = 0,989) [läst i fulltext]. Omvänt ger det omkrets ∝ M^0,356
  [egen räkning], alltså något över geometrins ⅓.
- Dick & Clemente 2017 (översikt): geometrisk skalning ger längder ∝ M^0,33,
  ytor ∝ M^0,67 och därmed spänningar ∝ M^0,33 (s. 2); djur från 0,04 till
  300 kg håller ändå liknande säkerhetsfaktorer, med toppspänningar två
  till tio gånger under brottgränsen (s. 2); McMahons elastiska likformighet
  stämmer för hovdjurens ben men över ett stort storleksspann skalar benen
  närmare isometri, och även med McMahons proportioner skulle spänningen
  växa som M^0,28 (s. 3, efter Biewener) [läst i fulltext].

**Hållningen löser det som benen inte löser.**
- Biewener 1989: toppspänningen i benen är oberoende av storleken
  (säkerhetsfaktor mellan 2 och 4); små djur springer hukade, större mer
  upprätt; kraften musklerna måste ge går som M^0,74; priset är troligen
  sämre manöverförmåga och acceleration hos stora djur [läst
  sammanfattningen] (`biewener-1989`). Det är primärkällan bakom både
  Pontzers s. 1753 och Hutchinsons fig. 3A.
- Dick & Clemente 2017: EMA skalar som M^0,25–0,26 (s. 3 och fig. 2), men
  över omkring 300 kg ökar den inte längre (s. 4) [läst i fulltext].
- **Kattdjuren är undantaget.** "Felids are one such group in which posture
  does not vary across body masses ranging from 4 to nearly 200 kg … felids
  maintain a crouched posture, even at large body sizes" (Dick & Clemente
  s. 4, efter Day & Jayne) [läst i fulltext]. Day & Jayne 2007: nio
  kattarter från under 4 kg till nästan 200 kg; bara tre av 24 vinklar
  ändrades signifikant med massan; "larger species of felids did not have
  more upright limbs than smaller species" [läst sammanfattningen]
  (`day-2007`). Detta rör förlagan direkt, se avvikelse 4.
- Jenkins 1971 (J. Zool. 165: 303–315): av åtta arter filmade med röntgen
  var det bara katten, och i mindre grad klippgrävlingen, som gick med benen
  under kroppen på det sätt som räknats som däggdjurens typiska; hos de sex
  andra (bl.a. råtta, hamster, iller) arbetar överarm och lår mer vågrätt än
  lodrätt [läst sammanfattningen; ingen post, se listan].

**Kroppens täthet.** Kapitlets "density of water" som konvention (rad 260)
och materialets "[allmän kunskap — källa behövs]" har jag inte hittat en
mätt källa för hos landdäggdjur. Det närmaste jag läst är Thompsons mening
om valen (ovan) [läst i fulltext]; den belägger inte 1 000 kg/m³ för ett
litet landdäggdjur.

## 2. Munnen och betet

**Illius & Gordon 1987** (finns i `refs/`). 32 betande arter av Ruminantia
ur British Museums samling, bergsrörbock 30 kg till vattenbuffel 1 200 kg;
incisivbredden = 8,6·W^0,36 mm; regressionen ln(bredd) = 2,15 (±0,133) +
0,36 (±0,027)·ln W; 84,8 % av variansen; n = 32 (s. 991) [läst i fulltext].
exp(2,15) = 8,58 [egen räkning]. "On the very short swards, the only
unrestricted bite dimension lies along the biting surface formed by the
incisors, and so intake scales to [W^0,36]" (s. 993) [läst i fulltext;
exponenten på raden är bortfallen i textlagret]. Vid 55 mm gräs gick
dygnsintaget som W^0,42 mot W^0,75 på obegränsande höjd (s. 993) [läst i
fulltext; siffrorna är skadade i textlagret och bör kontrolleras i pdf:en
innan de trycks].

**Gordon & Illius 1988.** Arter som mest äter gräs har bredare och plattare
incisivbåge än lika stora arter som äter blad och kvistar, vilket tolkas
som en följd av hur födan sitter spridd på plantan [läst sammanfattningen]
(`gordon-1988`). Crossref ger bara startsidan 15; slutsidan har jag inte
belagt.

**Nosens form.** Tennant & MacLeod 2014: 125 nu levande idisslararter,
premaxillans profil underifrån, geometrisk morfometri. Betare och
kvistätare går **inte** att skilja entydigt på nosprofilen; formerna bildar
ett kontinuum med stort överlapp; ändå hamnar 83,8 % rätt när arterna
klassas efter närmaste gruppcentroid; formvariationen följer kroppsmassan
(sammanfattningen s. 1; urvalet i metodavsnittet) [läst i fulltext]
(`tennant-2014`). Regeln "betare trubbig, kvistätare spetsig nos" är
alltså en tendens, inte en regel. Ursprungsarbetet, Janis & Ehrhardt 1988
(Zool. J. Linn. Soc. 92: 267–284), har ingen sammanfattning i Crossref
[bara bibliografiskt belagd; ingen post].

**Hypsodonti.** Damuth & Janis 2011: höga tandkronor hör ihop med bete, men
författarna visar "how soil consumption, rather than the consumption of
grass plants per se, may be the missing piece of the puzzle" [läst
sammanfattningen] (`damuth-2011`). Kapitlet nämner inte tandkronor;
modellen har inget tandslitage.

**Tuggan** (finns i `refs/`). Shipley m.fl. 1994: arterna väger 0,05–547 kg
(lämlar, präriehundar och kaniner ingår); största tuggan ∝ M^0,72;
bittiden skalar inte och är i medel 0,015 min/tugga (SE 0,025, spann
0,007–0,037; längst hos älg 0,037 och navelsvin 0,027) (sammanfattningen
och resultatdelen) [läst i fulltext]. Tuggans exponent skilde sig
signifikant från den förutsagda 1,0 [läst i fulltext]. Konstanten i
S_max-ekvationen går inte att läsa i textlagret [ej verifierat mot källan].
Till skillnad från Illius & Gordon täcker Shipley alltså modellens
massor nedåt (0,05 kg).

**Betesdjupet och tuggans yta.** Laca m.fl. 1992 (nötkreatur, 750 kg,
handbyggda bestånd): tuggans yta är inte konstant utan minskar med
tätheten och ökar med höjden, med en platå på omkring 170 cm² satt av
tungans svep; betesdjupet ökar linjärt med höjden; både täthet och höjd
behövs för att förutsäga tuggans vikt [läst sammanfattningen; ingen post].
Det gäller ett djur som samlar gräset med tungan och säger inget om en
smågnagares eller kanins bett.

**Kontrollen av tävlingen bita–tugga.** Gross m.fl. 1993: tolv arter över
fyra tiopotenser i massa; modellen förklarade i medel 77 % av variansen i
intagstakt; bearbetningen i munnen, inte avbitandet, sätter taket [läst
sammanfattningen; ingen post]. Det är den modell kapitlets ekvation
(rad 103–105) återger.

**Tackorna** (finns). Szymczak m.fl. 2020: sex tackor, 61,9 ± 5,5 kg;
intagstaktens modell når 5,61 g TS/min och tuggans massa 91,52 mg TS vid
22,8 cm gräshöjd (kvadratiska modeller) [läst i fulltext].

## 3. Räckvidden

- du Toit 1990: giraff, kudu, impala och stenbock i Kruger; medelhöjderna
  är tydligt skiktade, men kuduns, impalans och stenbockens spann
  överlappar så mycket att skiktningen "probably only separates giraffe
  from the other species"; tjurar betar högre än kor, ofta med huvud och
  hals lodrätt uppsträckta [läst sammanfattningen] (`dutoit-1990`, finns).
- Cameron & du Toit 2007 (finns): giraffer får mer bladmassa per tugga
  högt i trädet; inhägnade träd visade ingen skillnad i bladmassa per skott
  mellan höjderna, kontrollträden signifikant skillnad; slutsats: giraffer
  betar högt för att slippa konkurrensen från mindre bladätare
  (sammanfattningen, s. 130) [läst i fulltext].
- Woolnough & du Toit 2001 (finns): tabell 2, bladens torrvikt per
  "giraffe browse unit" 0,35 ± 0,21 / 0,56 ± 0,14 / 0,59 ± 0,20 g vid de tre
  höjdklasserna [läst i fulltext]. Enheten är en avklippt kvistlängd som
  ska motsvara en girafftugga, inte en iakttagen tugga.
- Simmons & Scheepers 1996 säger emot: under torrtiden betar giraffer mest
  från låga buskar, korna över halva tiden med halsen vågrätt, och övriga
  bladätare delar knappt upp höjden; författarna föreslår sexuellt urval
  (tjurarnas slag med huvud och hals) [läst sammanfattningen]
  (`simmons-1996`). Mitchell m.fl. 2009 fann å sin sida inga skillnader i
  halsens och huvudets mått mellan könen vid samma massa hos 17 hanar och
  21 honor och avvisar förklaringen [läst sammanfattningen; ingen post].
- Wilkinson & Ruxton 2012 (finns): de flesta långa halsar förklaras av
  födosöket; hos giraff, sköldpaddor och kanske sauropoder högt bete; hos
  kameler, vadare och strutsfåglar gällde urvalet benen och halsen följde
  för att nå marken och vattnet [läst sammanfattningen].
- Danowitz m.fl. 2015: 71 halskotor från 11 taxa i alla sju underfamiljer
  av Giraffidae; halsens förlängning är anisometrisk och "unexpectedly
  precedes Giraffidae"; inom familjen förlängs kotans främre del först och
  den bakre sedan; okapin och sivatherierna har sekundärt förkortade kotor
  (sammanfattningen, avsnitt 4.4 och slutsatsen) [läst i fulltext, ur
  PMC:s XML; ingen pdf sparad] (`danowitz-2015`).
- **Gerenuken.** Leuthold 1978 (J. Anim. Ecol. 47(2), från s. 561) beskriver
  arten som ren bladätare i lätt buskmark; sammanfattningen säger inget om
  att den står på bakbenen [läst sammanfattningen; ingen post; slutsidan
  inte belagd, Crossref ger bara 561]. Något belägg för hur högt en liten
  växtätare når, kapitlets saknade `z_r` (rad 150–151), har jag inte
  funnit.

## 4. Benen och farten

**Heglund & Taylor 1988** (finns). 16 arter, 30 g möss till 200 kg hästar;
lägsta, föredragna och högsta uthålliga fart i trav och galopp skiljer nio
gånger mellan mus och häst, "about the 0·2 power of body mass";
frekvenserna ∝ M^−0,15; 5,0 J/kg per steg vid föredragen trav
(sammanfattningen) [läst i fulltext]. Tabellraderna: föredragen travfart
1,09·M^0,222 (r 0,83), stegfrekvens 3,35·M^−0,130 (r 0,84) [läst i
fulltext]. Galoppen: frekvensen ökar "typically about 10 % for a doubling
of speed" [läst i fulltext]. Steglängden 0,325·M^0,352 m, 41,5 cm vid 2 kg,
och hela tabell 21-matt (mun, trav, steg) återskapas ur ekvationerna
[egen räkning].

**Froudetalet och likformig gång.** Alexander & Jayes 1983: olika däggdjur
rör sig dynamiskt likformigt när de går med samma Froudetal; hypotesen
håller i många fall för de "kursoriella" fyrfotadjuren, dit de flesta över
5 kg hör, och sämre mellan kursoriella och icke kursoriella [läst
sammanfattningen] (`alexander-1983`). Förbehållet träffar modellens djur
på 0,2–4 kg, som ligger under gränsen. Pontzer 2007 använder Froudetalet
0,5 som gräns och hänvisar dit (s. 1755) [läst i fulltext]. Alexander 1976
(Nature 261: 129–130) [bara bibliografiskt belagd; ingen post].

**Maxfarten mot massan.**
- Garland 1983 (J. Zool.): 106 däggdjursarter, 0,016–6 000 kg; maxfart =
  23,6·M^0,165 (±0,036) km/h, r² = 0,439 (ekv. 6, s. 166–167; tabell II,
  s. 164); under 300 kg (n = 87) 23,3·M^0,225 (ekv. 7); sambandet är krökt
  och ett polynom passar bättre (r² = 0,574), med högsta förutsagda fart
  56 km/h vid 119 kg (s. 159 och 163); inom Artiodactyla, Carnivora och
  Rodentia är maxfarten oberoende av massan (tabell II: gnagare n = 23,
  0,016–9 kg, exponent 0,004 ± 0,138); hardjuren (n = 8, 1,5–4,6 kg,
  40–72 km/h) är i medel mer än fyra gånger så snabba som lika stora gnagare
  (s. 165); maxfarten är i medel något mer än dubbla den högsta aeroba
  farten (s. 157) [läst i fulltext] (`garland-1983b`).
- Iriarte-Díaz 2002: 142 arter; den relativa maxfarten (kroppslängder per
  sekund) skalar olika hos små och stora däggdjur: nästan oberoende av
  massan bland de små, starkt fallande bland de stora [läst
  sammanfattningen] (`iriartediaz-2002`).
- Dick & Clemente 2017: bland däggdjur utom kattdjur (n = 142) ligger
  farttoppen vid 121 kg, och bara 18 % av arterna ligger över (s. 6–7, fig.
  4) [läst i fulltext].
- Hirt m.fl. 2017 (Nat. Ecol. Evol. 1: 1116–1122) [bara bibliografiskt
  belagd; förtrycket spärrat, se listan; ingen post].
- Christiansen 2002 (finns): 76 arter; "no bivariate regression of log body
  mass or cube root of body mass to" log fart var signifikant (s. 695),
  men med rå massa mot log fart finns "a slight, but significant
  correlation" (R = 0,2233) (samma stycke; sidan 695 enligt materialet,
  inte avläst av mig i textlagret); slutmeningen om att djuren inte
  optimerar för att springa mycket fort står i sammanfattningen (s. 685)
  [läst i fulltext]. Minsta massan 3,4 kg [ej verifierat mot källan i det
  här passet].
- Garland & Janis 1993 (finns): 49 arter, 2,5–2 000 kg; med oberoende
  kontraster samvarierar maxfarten inte signifikant med massan; bland de
  32 helt kursoriella arterna förutsäger bakbenets längd (korrigerad för
  storlek) farten med r² = 16 %, medan kvoten mellanfot/lårben inte gör det
  (sammanfattningen) [läst i fulltext].
  Sidnumren har jag inte läst av; posten i references.bib saknar dem.

**Gångarter.** Hoyt & Taylor 1981 (Nature 292: 239–240) och Kram & Taylor
1990 (Nature 346: 265–267) [bara bibliografiskt belagda; inga
sammanfattningar i Crossref; inga poster]. Pennycuick 1975/76: gnu och
thomsongasell i fält; stegfrekvensen går som ungefär längden upphöjd till
−0,5 i skritt, trav och kort galopp hos 14 arter [läst sammanfattningen;
ingen post].

**Transportkostnaden.**
- Pontzer 2007 (finns): summan av benens längder överskattar den effektiva
  benlängden "because of the crouched posture adopted by many species; an
  effect that is magnified in smaller species (Biewener, 1989)" (s. 1753);
  ekv. 1 är LiMb-modellens kostnadsekvation, inte regressionen; analysen
  med N = 28 innehåller fem reptiler och fyra leddjur; kurvan
  y = 90,284·x^−0,77, r² = 0,98, står i figuren; tabell 1 (s. 1754) ger
  råtta 0,20 kg / 4,9 cm, katt 4,0 kg / 22 cm, get 23,0 / 42,9, hund
  26,3 / 39,0, karibu 73,5 / 98,8; tabell 2 hund 5,60 / 24,0 och
  37,9 / 56,0 [läst i fulltext]. Regressionen över de sju punkterna ger
  h = 0,1044·M^0,472 m, r² = 0,979, och 4,9 / 6,8 / 10,4 / 14,5 / 20,1 cm
  vid tabellens fem massor [egen räkning; stämmer med kapitlet].
- Taylor m.fl. 1982 (finns som post): ny allometrisk ekvation för
  syreförbrukningen som funktion av fart och massa ur 62 fågel- och
  däggdjursarter [läst sammanfattningen]. Tucker 1970 (Comp. Biochem.
  Physiol. 34: 841–846) [bara bibliografiskt belagd; ingen post].
- Kilbourne & Hoffman 2013 (finns): 44 arter i åtta ordningar; frambenets
  längd ∝ M^0,40 och bakbenets ∝ M^0,37; gnagarnas lutningar är 0,30 (fram)
  och 0,27 (bak), rovdjurens 0,42 (Results, "Limb length") [läst i
  fulltext].
- Basu & Hutchinson 2021 (finns): giraffer går med EMA 0,34 (± 0,05)
  [läst i fulltext]. Hutchinson 2021, fig. 3A: EMA ∝ M^0,26 upp till
  274 kg, toppen 1,2 hos hästar, N = 12, R² = 0,87 (efter Biewener 2005)
  [läst i fulltext].

**Dygnsförflyttning och hemområde.**
- Garland 1983 (Am. Nat., finns): DMD = 1,038·M^0,25 (±0,10) km/dygn, 76
  arter (ekv. 1); Carnivora (N = 13) går i medel 4,4 gånger så långt som
  övriga (N = 63) [läst i fulltext].
- Carbone m.fl. 2005: dagsvandringen skalar nära ¼-potensen av massan;
  djurätare går längst och har brantast skalning, fruktätare och växtätare
  mellan respektive låga exponenter; hos primater ingen skalning; gruppens
  storlek ökar dagsvandringen hos rovdjur men inte i andra grupper [läst
  sammanfattningen] (`carbone-2005`).
- Jetz m.fl. 2004: energibehovet ensamt förklarar inte hur brant
  hemområdet växer med massan; större djur förlorar mer till grannar, hos
  stora däggdjur över 90 % av resurserna [läst sammanfattningen]
  (`jetz-2004`).
- McNab 1963 [läst sammanfattningen: hemområdet bestäms främst av
  energiåtgången; jägare behöver större yta än växtätare; inga tal i
  sammanfattningen; ingen post]. Harestad & Bunnell 1979: H = 0,002·W^1,02
  för växtätare, 0,059·W^0,92 för allätare, 0,11·W^1,36 för rovdjur [läst
  sammanfattningen; enheterna står inte där; ingen post].

## 5. Förlagan

Förlagan är en **katt** (rad 243, 259), inte en hare eller kanin.

- **Tre segment i sicksack.** Fischer m.fl. 2002: åtta små däggdjursarter;
  "a three-segmented limb with zigzag configuration of segments is mainly
  displaced at the scapular pivot or hip joint, both of which have the same
  vertical distance to the ground"; de övre delarna (skulderblad, lårben)
  står för mer än halva framdriften i symmetriska gångarter; i galopp ger
  ländryggens böjning halva steglängden; kinematiken är oberoende av
  släktskap och levnadssätt [läst sammanfattningen] (`fischer-2002`,
  finns, märkt saknas). Det stöder förlagans tre bensegment och att fram-
  och bakbenets svängpunkter ritas på samma höjd. Det säger också att
  steget hos små däggdjur inte är ett stelt bens pendling kring höften,
  vilket rör konventionen "benet är halva steget" (rad 210).
- **Kattens hållning** se avsnitt 1 (Day & Jayne, Jenkins).
- **Sju halskotor.** Varela-Lasheras m.fl. 2011: däggdjurens sju halskotor
  är "remarkably constant in number, regardless of their neck length";
  svanens hals har 22–25 kotor, giraffens sju mycket långa (s. 1);
  undantagen är sengångare och manater; förklaringen som prövas är att
  ändrat antal följs av skadliga bieffekter, och att låg ämnesomsättning
  och aktivitet har lättat urvalet hos just de två grupperna
  (sammanfattningen, s. 1–2) [läst i fulltext] (`varelalasheras-2011`).
  Kapitlets "trunk, head, neck, four legs of three joints and a tail"
  (rad 222–223) får här ett belägg för hur fast planen ligger.
- **Proportionernas konstans.** Prothero 1992: vikt och yta fördelas
  ungefär lika mellan huvud–bål, framben och bakben över ett stort
  viktspann; "adult land mammals do exhibit geometric similarity over a
  substantial weight range" [läst sammanfattningen; ingen post]. Det
  stöder kapitlets "Size barely changes the proportions" (rad 258) för
  naturen, inte bara för ritningen.
- **Belyaev m.fl. 2025** (finns, text): hos övriga megaväxtätare är
  huvudets och halsens längd ungefär lik benens segmentsumma (~65 % mot
  ~85–95 % av bålen), hos elefanterna ~70 % mot ~140 %; benhöjden hos
  noshörningar och flodhästar ~85–95 %, hos hästdjur och kameler
  ~110–120 %, hos elefanter 130–150 %; kortare hals minskar momentet vid
  manken [läst i fulltext].
- **Seymour & Snelling 2025** (finns, text): 77 mmHg per meter; giraffens
  vänsterkammare 16 % av vilometabolismen, 8,9 % hos en eland på 651 kg
  enligt allometrin, 21 % hos "elaffen" (286 mmHg mot giraffens 214);
  kammarens andel 4,08·M^0,12 % (efter Snelling & Seymour 2024); benens
  förlängning föregick halsens [läst i fulltext].
- **Schemat i Wikimedia Commons.** Commons API ger för både
  `File:Scheme cat anatomy.svg` och `-en.svg` licensens kortnamn
  "CC BY-SA 3.0" och som upphov en användare bakom den ursprungliga
  bitmappen plus en vektorversion [läst: API-svaret 6 dec 2026].
  Kapitlets not säger CC BY-SA 2.5, se avvikelse 14.

---

## Nycklar, läsnivå och sparade filer

Nya poster (20; tio lästa i fulltext):

| nyckel | läsnivå | sparad pdf (`refs/inkommande/`) |
|---|---|---|
| `galilei-1638` | fulltext (s. 130–132) | `galilei-1638.pdf` (IA: dialoguesconcern00galiuoft, 340 s.) |
| `haldane-1927` | fulltext (essän s. 18–26) | `haldane-1927.pdf` (IA: possibleworldsot1927hald) |
| `thompson-1917` | fulltext (kap. II s. 17–22; rubriken kap. XVII, s. 719–721) | `thompson-1917.pdf` (IA: ongrowthform1917thom) |
| `huxley-1932` | fulltext (kap. I, s. 5 och 13) | `huxley-1932.pdf` (IA: problemsofrelati00huxl) |
| `dick-2017` | fulltext | `dick-2017.pdf` (PLOS) |
| `garland-1983b` | fulltext | `garland-1983b.pdf` (författarens sida vid UC Riverside) |
| `tennant-2014` | fulltext | `tennant-2014.pdf` (PLOS) |
| `campione-2012` | fulltext (sammanfattning, tabell 1, metod) | `campione-2012.pdf` (BMC) |
| `varelalasheras-2011` | fulltext (s. 1–3) | `varelalasheras-2011.pdf` (BMC) |
| `danowitz-2015` | fulltext ur PMC:s XML (NCBI E-utilities) | ingen pdf; `k21/dl/PMC4632521.efetch.xml` |
| `mcmahon-1975` | sammanfattning | – |
| `biewener-1989` | sammanfattning | – |
| `day-2007` | sammanfattning | – (fri hos förlaget, spärrad) |
| `gordon-1988` | sammanfattning | – |
| `damuth-2011` | sammanfattning | – |
| `simmons-1996` | sammanfattning | – |
| `alexander-1983` | sammanfattning | – |
| `iriartediaz-2002` | sammanfattning | – (fri hos förlaget och i universitetsarkiv, båda spärrade) |
| `carbone-2005` | sammanfattning | – |
| `jetz-2004` | sammanfattning | – |

För böckerna har jag läst de angivna sidorna, inte hela verket.

Befintliga nycklar som passet läst om eller läst sammanfattningen av:

| nyckel | läst nu | anmärkning |
|---|---|---|
| `illius-1987`, `shipley-1994`, `szymczak-2020`, `heglund-1988`, `pontzer-2007`, `kilbourne-2013`, `garland-1983`, `garland-1993`, `christiansen-2002`, `basu-2021`, `hutchinson-2021`, `moralesgarcia-2021`, `cameron-2007`, `woolnough-2001`, `belyaev-2025`, `seymour-2025`, `mcmahon-1973` | fulltext (textlagren i `k21/reftxt/`), de ställen kapitlet lutar sig mot | pdf/text finns redan i `refs/` |
| `alexander-1979`, `silva-1998`, `dutoit-1990`, `wilkinson-2012`, `fischer-2002`, `taylor-1982` | sammanfattningen | fortfarande ingen fulltext; posterna i references.bib saknar doi (Crossref: 10.1111/j.1469-7998.1979.tb03964.x, 10.2307/1382839, 10.1111/j.1365-2028.1990.tb01136.x, 10.1111/j.1469-185X.2011.00212.x, 10.1242/jeb.205.9.1315, 10.1242/jeb.97.1.1) |

Anmärkningar till befintliga poster: `fischer-2002` har i references.bib
bara startsidan; Crossref ger 205(9): 1315–1338. `wilkinson-2012`: Crossref
anger utgivningsår 2011 (online) och band 87(3): 616–630 (tryckt 2012).

## Kapitlets `\note{...}`

| rad | noten | läge efter passet |
|---|---|---|
| 30–31 | "Silva and Alexander not accessible; exponents from the abstract and from the anatomy document" | Kvarstår. Båda är stängda hos förlagen. Sammanfattningarna lästa nu: Silva 0,359 stämmer; Alexander ger 0,35 för längder och 0,36 för diametrar (37 arter), med Bovidae nära 0,25. "Close to one-third" håller. Anatomidokumentets "M^0,31–0,35" står inte i sammanfattningen. |
| 125 | anatomidokumentet beskriver fortfarande den svepta ytan | Intern, ingen källfråga. Bekräftat vid läsningen: `docs/djurens-anatomi.md` avsnitt 1 kallar ännu munnen "budgeten i skugga (instrument)". |
| 139 | "one run per seed; not tested against noise" | Intern, ingen källfråga. |
| 228 | "Wilkinson and Ruxton read only in the abstract" | Kvarstår (stängd). Sammanfattningen läst nu och täcker meningen, med tillägget att källan skriver "ratites" vid sidan av kameler och vadare. |
| 243 | "Wikimedia Commons, 'Scheme cat anatomy', CC BY-SA 2.5; credit it if the figure shows it" | Commons API anger CC BY-SA 3.0 som licensens kortnamn för filen. Kontrollera filsidan för hand (flera licenser kan gälla) innan krediten sätts; upphovet är en bitmapp av en användare och en vektorversion av en annan. |

## Ställen där kapitlets text säger något som källorna inte stöder

1. **Rad 25–28, McMahon.** "bones should keep a constant margin against
   buckling" stämmer som princip, men 1973 års artikel prövar regeln på
   träd och för bara över resonemanget på djur; mätningarna på djurens ben
   kom 1975. Viktigare: stycket fortsätter med Silva och Alexander utan att
   säga att deras tal talar **emot** McMahon. Alexander m.fl. fann
   elastisk likformighet bara hos Bovidae, Silva att längden följer
   geometrin, och Garland 1983 (s. 157) att farterna inte stöder modellen.
   Som stycket står kan läsaren tro att 0,36 och ⅓ är McMahons utfall.
2. **Rad 32–33, Kilbourne & Hoffman.** 0,40 är frambenet; bakbenet har
   0,37, och gnagarna 0,30 respektive 0,27 (under geometrins ⅓). För
   modellens små djur är alltså "benen växer oproportionerligt" inte
   belagt i källan; mönstret bärs av de större grupperna.
3. **Rad 35–39, hukningen.** Pontzer s. 1753 säger att hukningen är större
   hos mindre arter och hänvisar till Biewener 1989; primärkällan bör stå.
   "A rat or a vole": sorken finns inte i Pontzer (råttan gör det). EMA-
   sambandet gäller upp till 274–300 kg, inte obegränsat.
4. **Rad 35–39 och 199–204, katten.** Regeln "små hukar, stora står rakt"
   gäller mellan grupper men inte inom kattdjuren, som behåller hukad
   hållning från 4 till nästan 200 kg (Day & Jayne 2007; Dick & Clemente
   2017 s. 4). Förlagan är en katt, och höftkurvan är dragen genom råtta,
   katt, hundar, get och karibu, alltså tvärs över grupper med olika
   hållning. Meningen "The exponent lies above Kilbourne and Hoffman's
   0.40, as it should if small animals crouch" (rad 203) är rimlig men
   vilar på sju punkter ur fem arter, och den enda punkten under 4 kg är
   råttan.
5. **Rad 92–96.** Källan säger att små djur klarar kortare gräs i
   *modellen* (Illius & Gordons modell kördes för 30–960 kg); det är ett
   modellresultat, inte en mätning. Texten läser som iakttagelse.
6. **Rad 88, 98, 161, 173, 231–232, förnamn.** "Andrew Illius and Iain
   Gordon": artikeln och Crossref ger bara A. W. Illius och I. J. Gordon;
   förnamnen står inte i något jag läst. "Lisa Shipley", "Norman Heglund",
   "Per Christiansen", "Roger Seymour" och "Edward Snelling" står i
   källorna. "Richard Taylor": källan skriver C. Richard Taylor. "Thomas
   McMahon" står i artikeln.
7. **Rad 110–111, Woolnough.** Tabell 2 mäter bladvikt per avklippt
   "giraffe browse unit", inte per tugga, och skillnaden ligger mellan den
   lägsta höjden och de två övre (0,35 mot 0,56 och 0,59). "A bite holds
   more leaf higher up" är Cameron & du Toits formulering, inte Woolnoughs
   mätning.
8. **Rad 111–112, giraffen.** Cameron & du Toit stöder meningen, men du
   Toit 1990 fann att höjden bara skiljer giraffen från de övriga, och
   Simmons & Scheepers 1996 att giraffer under torrtiden mest betar lågt.
   "Height divides food among browsers" är starkare än fältstudierna:
   höjden skiljer giraffen från resten, inte bladätarna sinsemellan.
9. **Rad 112–115, Morales-García.** Källan har 70 nu levande och 45
   utdöda arter; "carnivores intermediate to short". Växtätarnas höga
   mekaniska fördel för båda musklerna stämmer.
10. **Rad 169–171, Pontzer.** "[eq. 1]" pekar på LiMb-modellens ekvation;
    regressionen över 28 arter står i figuren (y = 90,284·x^−0,77). Av de
    28 är fem reptiler och fyra leddjur. Den strängaste analysen (grupp 1)
    gav 97 %.
11. **Rad 171–175, toppfarten.** Garland & Janis: 16 % gäller de 32 helt
    kursoriella arterna och benlängd korrigerad för storlek. Christiansens
    "no allometry at all" är för starkt: samma sida redovisar ett svagt men
    signifikant samband med rå massa (R = 0,22), och urvalet börjar enligt
    materialet vid 3,4 kg. Över hela spannet finns en allometri: Garland 1983 fann
    M^0,165 för 106 arter (M^0,225 under 300 kg) och en topp vid 119 kg,
    Dick & Clemente 121 kg. Inom ordningar, och bland gnagarna 0,016–9 kg,
    är maxfarten däremot oberoende av massan. För modellens massor är
    alltså "ingen allometri inom gruppen" belagt, men inte med den källa
    kapitlet anför (som gäller 3,4 kg och uppåt).
12. **Rad 178–180.** "carnivores four times as far": källan säger 4,4.
    "mammals walk": källans storhet är daglig förflyttning ur
    fältstudier av mycket olika slag; Garland påpekar själv spridningen.
13. **Rad 223–226, Belyaev.** "Among large herbivores" bör vara
    megaväxtätarna noshörningar och flodhästar; för hästdjur och kameler
    ger källan ben på 110–120 % av bålen. Talen ~65 % och ~85–95 % står
    som ungefärliga i källan.
14. **Rad 243, licensen.** Se nottabellen: API:et säger CC BY-SA 3.0.
15. **Rad 147–149.** "more than a factor of ten outside the data": 30 kg
    mot modellens 4 kg är 7,5 gånger, mot 2 kg 15 gånger och mot 0,2 kg
    150 gånger [egen räkning]. Påståendet håller för allt utom de största
    djuren. Värt att tillägga i texten: Shipleys tuggdata går ned till
    0,05 kg, så det är bara munnens bredd som är extrapolerad.
16. **Rad 229–233.** "8.9 per cent in an ordinary mammal of its weight":
    källan räknar på en eland av giraffens massa, 651 kg, ur en allometri
    över 22 arter. Stämmer; "figs. 1–2" stämmer.
17. **Rad 22–25.** Huxley, som gav potenslagen dess form, kallade den
    1932 "heterogony"; ordet allometri är från 1936. Texten påstår inget
    fel, men om Huxley 1932 anförs för ordet blir det fel.

Kontrollerat och utan anmärkning: rad 88–92 (Illius & Gordon, s. 991),
rad 98–101 (Shipley), rad 106–108 (tackorna: 61,9 kg, 91,52 mg, 5,61
g/min), rad 161–167 (Heglund & Taylor), rad 175–178 (Basu: EMA 0,34; Kilbourne:
benens tröghetsmått växer med positiv allometri, sammanfattningen), rad 197–203 (steget 41,5 cm; höftkurvan 0,104·M^0,472, råttan
4,9 och katten 20 mot 22), tabell 21-matt raderna mun, trav, steg och höft
[egen räkning ur källornas ekvationer], rad 127–130 (tuggan 3,6–4,8 mg vid
30–40 g/m² och 11 mm mun; 4 mg / 0,015 min = 0,27 g/min) [egen räkning].

## Påståenden jag inte lyckades belägga

- Kroppens täthet omkring 1 000 kg/m³ hos ett litet landdäggdjur (rad 260;
  materialet 21.1).
- Getternas foderplatser, "upp till 55 cm från mitten" och mankhöjden
  62–80 cm (rad 250–251; anatomidokumentet avsnitt 2). Inget av
  dokumenten namnger källan, så jag kunde inte söka den.
- Hur högt en liten växtätare når (rad 150–151); gerenukens stående på
  bakbenen (Leutholds sammanfattning nämner det inte).
- Minsta massan 3,4 kg i Christiansens urval (rad 173).
- Konstanten i Shipleys S_max-ekvation, och därmed kapitlets "mouth fills
  only above about 70 grams per square metre" (rad 132) räknat från
  källan. Med 11 mm mun motsvarar 70 g/m² en tugga på 8,5 mg [egen
  räkning]; om det är Shipleys S_max vid 2 kg har jag inte kunnat läsa ur
  textlagret (tabell 4 i `refs/shipley-1994.pdf`).
- Årtalet 1926 för Haldanes essä.
- Slutsidorna för Gordon & Illius 1988 och Leuthold 1978 (Crossref ger
  bara startsidan).
- Clutton-Brock & Harveys 8,0·M^0,33 (materialet 21.2): Crossref-sökningen
  gav inget svar, boken inte sökt vidare.

## Belagda mot Crossref men utan post

Alla hämtade ur Crossref 6 december 2026 (`k21/cr/`). Läsnivån står efter
varje.

- Hirt, Jetz, Rall & Brose (2017). A general scaling law reveals why the largest animals are not the fastest. Nature Ecology & Evolution 1(8): 1116–1122. doi:10.1038/s41559-017-0241-4 [post; förtryck doi:10.1101/095018]
- Hoyt & Taylor (1981). Gait and the energetics of locomotion in horses. Nature 292(5820): 239–240. doi:10.1038/292239a0 [post]
- Kram & Taylor (1990). Energetics of running: a new perspective. Nature 346(6281): 265–267. doi:10.1038/346265a0 [post]
- Tucker (1970). Energetic cost of locomotion in animals. Comparative Biochemistry and Physiology 34(4): 841–846. doi:10.1016/0010-406X(70)91006-6 [post]
- Schmidt-Nielsen (1972). Locomotion: Energy Cost of Swimming, Flying, and Running. Science 177(4045): 222–228. doi:10.1126/science.177.4045.222 [post]
- Schmidt-Nielsen (1984). Scaling. Cambridge University Press. doi:10.1017/CBO9781139167826 [post]
- Alexander (1976). Estimates of speeds of dinosaurs. Nature 261(5556): 129–130. doi:10.1038/261129a0 [post]
- Pennycuick (1976; Crossref-nyckeln i `k21/` heter 1975). On the Running of the Gnu (Connochaetes taurinus) and other Animals. Journal of Experimental Biology 63(3): 775–799. doi:10.1242/jeb.63.3.775 [sammanfattning]
- McNab (1963). Bioenergetics and the Determination of Home Range Size. The American Naturalist 97(894): 133–140. doi:10.1086/282264 [sammanfattning]
- Harestad & Bunnel [så i Crossref] (1979). Home Range and Body Weight – A Reevaluation. Ecology 60(2): 389–402. doi:10.2307/1937667 [sammanfattning]
- Tucker, Ord & Rogers (2014). Evolutionary predictors of mammalian home range size: body mass, diet and the environment. Global Ecology and Biogeography 23(10): 1105–1114. doi:10.1111/geb.12194 [post]
- Biewener (1990). Biomechanics of Mammalian Terrestrial Locomotion. Science 250(4984): 1097–1103. doi:10.1126/science.2251499 [sammanfattning: säkerhetsfaktor två till fyra; upprätt hållning bär 0,1–300 kg]
- Biewener (2005). Biomechanical consequences of scaling. Journal of Experimental Biology 208(9): 1665–1676. doi:10.1242/jeb.01520 [post]
- Bertram & Biewener (1990). Differential scaling of the long bones in the terrestrial carnivora and other mammals. Journal of Morphology 204(2): 157–169. doi:10.1002/jmor.1052040205 [sammanfattning]
- Christiansen (1999). Scaling of the limb long bones to body mass in terrestrial mammals. Journal of Morphology 239(2): 167–190. [sammanfattning]
- McMahon (1975). Allometry and Biomechanics: Limb Bones in Adult Ungulates. The American Naturalist 109(969): 547–563. doi:10.1086/283026 [post]
- Economos (1983). Elastic and/or geometric similarity in mammalian design? Journal of Theoretical Biology 103(1): 167–172. doi:10.1016/0022-5193(83)90206-0 [post]
- Garcia & da Silva (2006). Interspecific allometry of bone dimensions: A review of the theoretical models. Physics of Life Reviews 3(3): 188–209. doi:10.1016/j.plrev.2006.07.002 [post]
- Prothero (1992). Scaling of bodily proportions in adult terrestrial mammals. American Journal of Physiology 262(3): R492–R503. doi:10.1152/ajpregu.1992.262.3.R492 [sammanfattning]
- Jenkins (1971). Limb posture and locomotion in the Virginia opossum (Didelphis marsupialis) and in other non-cursorial mammals. Journal of Zoology 165(3): 303–315. doi:10.1111/j.1469-7998.1971.tb02189.x [sammanfattning]
- Reilly, McElroy & Biknevicius (2007). Posture, gait and the ecological relevance of locomotor costs and energy-saving mechanisms in tetrapods. Zoology 110(4): 271–289. doi:10.1016/j.zool.2007.01.003 [post]
- Gould (1966). Allometry and size in ontogeny and phylogeny. Biological Reviews 41(4): 587–638. doi:10.1111/j.1469-185X.1966.tb01624.x [post]
- Huxley & Teissier (1936). Terminology of Relative Growth. Nature 137(3471): 780–781. doi:10.1038/137780b0 [post]
- Janis & Ehrhardt (1988). Correlation of relative muzzle width and relative incisor width with dietary preference in ungulates. Zoological Journal of the Linnean Society 92(3): 267–284. doi:10.1111/j.1096-3642.1988.tb01513.x [post]
- Laca, Ungar, Seligman & Demment (1992). Effects of sward height and bulk density on bite dimensions of cattle grazing homogeneous swards. Grass and Forage Science 47(1): 91–102. doi:10.1111/j.1365-2494.1992.tb02251.x [sammanfattning]
- Gross, Shipley, Hobbs, Spalinger & Wunder (1993). Functional Response of Herbivores in Food-Concentrated Patches: Tests of a Mechanistic Model. Ecology 74(3): 778–791. doi:10.2307/1940805 [sammanfattning]
- Ungar & Noy-Meir (1988). Herbage Intake in Relation to Availability and Sward Structure. Journal of Applied Ecology 25(3): 1045–. doi:10.2307/2403765 [sammanfattning]
- Shipley (2007). The influence of bite size on foraging at larger spatial and temporal scales by mammalian herbivores. Oikos 116(12): 1964–1974. doi:10.1111/j.2007.0030-1299.15974.x [sammanfattning]
- Laca, Sokolow, Galli & Cangiano (2010). Allometry and spatial scales of foraging in mammalian herbivores. Ecology Letters 13(3): 311–320. doi:10.1111/j.1461-0248.2009.01423.x [sammanfattning]
- Mitchell, van Sittert & Skinner (2009). Sexual selection is not the origin of long necks in giraffes. Journal of Zoology 278(4): 281–286. doi:10.1111/j.1469-7998.2009.00573.x [sammanfattning]
- Simmons & Altwegg (2010). Necks-for-sex or competing browsers? A critique of ideas on the evolution of giraffe. Journal of Zoology 282(1): 6–12. doi:10.1111/j.1469-7998.2010.00711.x [post]
- Leuthold (1978). On the Ecology of the Gerenuk Litocranius walleri. Journal of Animal Ecology 47(2): 561–. doi:10.2307/3801 [sammanfattning]
- Galis (1999). Why do almost all mammals have seven cervical vertebrae? Journal of Experimental Zoology 285(1): 19–26. [post]
- Hautier, Weisbecker, Sánchez-Villagra, Goswami & Asher (2010). Skeletal development in sloths and the evolution of mammalian vertebral patterning. PNAS 107(44): 18903–18908. doi:10.1073/pnas.1010335107 [post]
- Pontzer (2016). A unified theory for the energy cost of legged locomotion. Biology Letters 12(2). doi:10.1098/rsbl.2015.0935 [post]
- Young, Danczak, Russo & Fellmann (2014). Limb bone morphology, bone strength, and cursoriality in lagomorphs. Journal of Anatomy 225(4): 403–418. doi:10.1111/joa.12220 [post]
- Kraatz & Sherratt (2016). Evolutionary morphology of the rabbit skull. PeerJ 4: e2453. doi:10.7717/peerj.2453 [post]

Thompson 1917 har en Crossref-post via Biodiversity Heritage Library
(doi:10.5962/bhl.title.11332). Huxley 1932 gav inget svar i Crossref.

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten (Cloudflare "Just a moment…",
http 403, om inget annat sägs). Inget av detta har hämtats på annan väg.

| verk | länk | vad som hände |
|---|---|---|
| Hirt m.fl. 2017, förtrycket | https://www.biorxiv.org/content/10.1101/095018 | 403. Tidskriftens pdf (nature.com) gav en html-sida, alltså betalvägg. |
| Iriarte-Díaz 2002 | https://doi.org/10.1242/jeb.205.18.2897 och https://repositorio.uchile.cl/handle/2250/155996 | Universitetsarkivet svarade med botkontroll ("Verificando acceso"); förlaget se nästa rad. |
| Day & Jayne 2007 | https://doi.org/10.1242/jeb.02703 | 403 hos journals.biologists.com. |
| Fischer m.fl. 2002; Taylor m.fl. 1982; Pennycuick 1976; Biewener 2005 | https://doi.org/10.1242/jeb.205.9.1315, …/jeb.97.1.1, …/jeb.63.3.775, …/jeb.01520 | Samma värd som ovan; inte prövade var för sig efter spärren. Äldre årgångar brukar vara fria. |
| Gross m.fl. 1993 | https://oaktrust.library.tamu.edu/ (sök titeln) | 403 på bitströmmen. |
| Kraatz & Sherratt 2016 | https://peerj.com/articles/2453/ | 403. |
| Danowitz m.fl. 2015 (pdf) | https://doi.org/10.1098/rsos.150393 | 403 hos Royal Society och hos Europe PMC:s pdf-rendering; texten läst ur NCBI:s XML. |
| Pontzer 2016; Young m.fl. 2014; Hautier m.fl. 2010 | https://pmc.ncbi.nlm.nih.gov/articles/PMC4780550/, …/PMC4174024/, …/PMC2973901/ | Europe PMC:s pdf-rendering 403; REST-fulltexten gav http 500 för de två första; NCBI:s efetch lämnar inte ut Youngs text ("publisher does not allow downloading"). Hautier inte prövad. |

Stängda hos förlaget (ingen fri kopia funnen via OpenAlex): Alexander m.fl.
1979, Silva 1998, du Toit 1990, Wilkinson & Ruxton 2012, Biewener 1989 och
1990, McMahon 1975 (båda), Gordon & Illius 1988, Janis & Ehrhardt 1988,
Damuth & Janis 2011, Laca m.fl. 1992, Simmons & Scheepers 1996, Alexander &
Jayes 1983, Alexander 1976, Hoyt & Taylor 1981, Tucker 1970, Carbone m.fl.
2005, McNab 1963, Jetz m.fl. 2004, Prothero 1992.

Europe PMC:s sök-API svarade tidvis 503 under passet; de poster där
uppslaget föll bort (bl.a. Hoyt, Carbone, Jetz, Fischer, Taylor, Day,
Pennycuick, Young, Tennant, Danowitz) har därför bara OpenAlex som belägg
för att ingen fri kopia finns.
