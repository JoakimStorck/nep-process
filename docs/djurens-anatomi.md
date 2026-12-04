# Djurens anatomi: kroppens mått, proportioner och räckvidd

Grunddokumentet för **djurets byggnad**: kroppens mått och proportioner,
munnen, hur långt och hur högt djuret når, benen och steget, skallen, och
förlagan som bilden ritar efter. Det samlades 4 december ur
`docs/bilden.md` 13.2, `docs/synens-axlar.md` §10b och
`docs/metabolismen.md` 15, där det låg spritt.

**Gränserna mot de andra grunddokumenten.**
- **`docs/metabolismen.md`** äger massan och vad den består av: mager vävnad,
  reserv, foster, vapenvävnad, askandel och kostnaderna. Anatomin gör mått av
  den.
- **`docs/synens-axlar.md`** äger hur djuret äter och rör sig: ätplatsen,
  tuggan, tidsbudgeten och farten i tick. Anatomin ger måtten de läser.
- **`docs/bilden.md`** äger hur kroppen ritas: detaljnivåer, gångcykel och
  vilka storheter som syns. Bilden läser måtten härifrån.

**Regeln:** ett mått som modellen läser ägs av `phenotype.py` och står här
med källa. Ett mått som bara bilden läser är konvention, och då står det
här som konvention. Ingen skillnad i form införs för att den syns. Den
måste komma ur något modellen bokför (`docs/bilden.md` 13.2).

## 1. Måtten modellen har — *Byggt*

| mått | formel | läses av | källa |
|---|---|---|---|
| kroppsdjupet | `(M_mager_våt / ρ)^⅓`, ρ ur askandelen (`phenotype.body_depth`) | vadningen (synen 10), betesytans räckvidd | geometri |
| betesytans räckvidd | `graze_reach_k · kroppsdjupet`, `graze_reach_k = 4` (`agent.py`) | betet i dag, betesytan `2rL + πr²` (metabolismen 3) | ingen, vald |
| munnens bredd | `8,6 · M^0,36` mm (`phenotype.munbredd_m`) | budgeten i skugga (0252, instrument) | Illius & Gordon 1987 |
| ätplatsens räckvidd `r_n` | `0,5 · (M/60 kg)^⅓` m (`phenotype.rackvidd_m`) | budgeten i skugga | svag, avsnitt 2 |
| travfarten | `1,09 · M^0,222` m/s (`phenotype.fardfart_m_min`) | budgeten i skugga | Heglund & Taylor 1988 |
| vapnets massa | `0,03 · predation · M_mager_våt` (metabolismen 11) | kostnaden, striden | massa, ingen form |

**Två vågräta räckvidder** (*räknat* 4 december). Betesytans räckvidd är
omkring 0,45 m vid 2 kg (`4 · 0,11 m`, mager våt massa omkring 1,5 kg och
askandelen 0,25). Ätplatsens `r_n` är 0,16 m. Båda säger hur långt djuret
når från sin punkt, men de skiljer sig nästan tre gånger. Bara den första
styr betet i dag. Den andra hör till ätandet som ska ersätta betesytan
(synen 10b). När det byggs utgår `graze_reach_k`, och `r_n` blir ensam
ägare.

## 2. Munnen och den vågräta räckvidden — *Byggt* som instrument (0252)

```
munnens bredd   b   = 8,6 · M^0,36 mm     framtändernas bredd, 32 arter av
                                           idisslare (Illius & Gordon 1987,
                                           J. Anim. Ecol. 56: 989);
                                           Clutton-Brock & Harvey 1983 ger
                                           8,0 · M^0,33 för 26 hovdjur
räckvidd        r_n ∝ M^⅓                  långa ben skalar nära geometrisk
                                           likformighet, M^0,31–0,35
                                           (Alexander m.fl. 1979)
                r_n ≈ 0,5 m vid ~60 kg     förankring: foderplatser för
                                           mjölkgetter (mankhöjd 62–80 cm)
                                           upp till 55 cm från mitten;
                                           ätplatsen är det djuret når utan
                                           att flytta frambenen
```

Förankringen av räckvidden är svag: en art, en uppställning i stall, och
getens vikt är antagen, inte uppgiven. Exponenten är däremot välgrundad.

## 3. Räckvidden uppåt — *Förslag* (4 december)

Hur högt munnen når, `z_r`. Varför det behövs (bladen sitter på olika höjd,
och de korta äter underifrån) står i `docs/synens-axlar.md` §10b
*Räckvidden uppåt* och `docs/vaxternas-livscykel.md` 10.1 steg 4.

`z_r` är en annan storhet än `r_n`, som är vågrät och förankrad i en
getkrubba. 10.1 lånade `r_n` som höjd i brist på annat. Med förlagans kropp
(avsnitt 4, konvention och inte källa) når huvudet sträckt uppåt 0,19 /
0,43 / 0,54 m vid 0,2 / 2 / 4 kg, och på bakbenen 0,31 / 0,69 / 0,87 m.
`r_n` och det sträckta huvudet skiljer sig med en faktor 2–3, så `z_r`
behöver en källa innan något byggs. Att resa sig på bakbenen är beteende
och tas inte med i första steget.

## 4. Förlagan

### 4.1 Varför vi ritar förlagan själva — *Beslutat* (4 december)

Floran har gräsplantans schema som förlaga för delarna (`docs/bilden.md`
9.12). Ett motsvarande schema för ett litet däggdjur fanns inte, och
artiklarna om kroppens och benens proportioner gick inte att nå (Silva
1998, Prothero 1992, Alexander m.fl. 1979, Fischer m.fl. 2002;
`refs/README.md` 9 och 13). Användaren beslöt därför att vi ritar förlagan
själva:
delarna efter katten i Wikimedia Commons schema "Scheme cat anatomy"
(CC BY-SA 2.5), måtten ur de källor vi har och ur modellen, och utseendet
så att det passar. Användaren: "Benens längd och kroppens slankhet är
sannolikt knutet till djurets snabbhet."

### 4.2 Steget ur farten — *Förslag*

Heglund & Taylor 1988 (`refs/heglund-1988.pdf`) ger farten och
stegfrekvensen vid föredragen trav, 16 arter från 30 g till 200 kg:

```
fart        v = 1,09 · M^0,222 m/s       ekv. 1 (redan i phenotype.py)
frekvens    f = 3,35 · M^−0,130 steg/s   tabell 3 (ekv. 2 är oläslig i pdf:en)
steglängd   λ = v / f = 0,325 · M^0,352 m       räknat ur de två
```

Inom traven stiger frekvensen linjärt med farten. Sträckt mot farten noll
skär linjen 1,23 ± 0,11 Hz, nästan oberoende av storleken (s. 305). Från den
lägsta travfarten till övergången till galopp stiger frekvensen 1,55 gånger.
I galopp ökar frekvensen bara omkring 10 % när farten fördubblas, så där
växer farten genom steglängden. Gångcykeln kan därför drivas av sträckan:
`λ(v) = v / f(v)`, med f linjär mellan 1,23 Hz och 3,35 · M^−0,130 vid
föredragen trav.

*Räknat:* vid föredragen trav är steglängden nästan exakt den nuvarande
längdkonventionen, 0,415 mot 0,416 m vid 2 kg och 0,255 mot 0,262 m vid
0,5 kg. Benlängden mot steglängden står inte i källan. Den blir konvention
i förlagan: benet svänger en vinkel vi väljer, och steget bestämmer då
benets längd.

### 4.3 Förlagans mått — *Beslutat* (4 december)

**Beslut (användaren, 4 december):** formen är godtagbar, och klienten
ritar kroppen efter den.

**Höftens höjd ur Pontzer — *Beslutat* och *Byggt* (0380, användaren 4
december).** Tidigare stod höften på `h = λ/2`, benets längd vid
grundvinklarna, i väntan på bättre underlag. Underlaget är Pontzer 2007
(`refs/pontzer-2007.pdf`). Den effektiva benlängden är höftens höjd när
djuret står, mätt från lårbenets trochanter till marken (s. 1755), och små
djur går hukade, så skelettets längd överskattar den (s. 1753, 1760).
*Räknat* ur tabell 1 (s. 1754), en regression i log–log över de sju
däggdjuren 0,2–74 kg med mätt höfthöjd (råtta, katt, hund i tre storlekar,
get, ren; r² = 0,98, residualerna inom 0,80–1,24):

```
höftens höjd   h = 0,104 · M^0,472 m     (förlagans `hoft_hojd`)
benets längd   l = λ/2                    (konvention som förut, ger segmenten)
```

Häst och elefant ligger utanför modellens massor och är inte med; med dem
blir exponenten 0,40. Råttan på 0,20 kg är den enda punkten under 4 kg, så
kurvan under den är en extrapolation (1,2 cm vid 10 g). Benet har samma
segment som förut men står böjt, och mer ju mindre djuret är: vid 0,4 kg
står höften på 6,8 cm med benet 11,8 cm. Vid 50 kg är benet nästan rakt
(66 mot 65 cm). Halsen följer benen (4.4) och blir kortare. Ögat står lägre:
0,08 / 0,13 / 0,19 m stående vid 0,3 / 1 / 2 kg mot 0,13 / 0,21 / 0,26 m
före, vilket ändrar sikten genom bladen (`docs/synens-axlar.md` 4, mätt i
0380).


Förlagan finns i `docs/djurets-forlaga.svg` och
`docs/djurens-varianter.svg`, genererade av `djurets_forlaga.py`. Bilderna spåras inte av git, eftersom
`*.svg` ignoreras, utan skapas med `python djurets_forlaga.py`. Skriptet
räknar varje mått ur formlerna ovan, så att klienten kan prövas mot samma
tal när kroppen byggs. I ritningen är modellens storheter blå och
konventionerna grå.

Kroppen ritas ur ramens massa M, alltså toppen vid referensfettet 8 %.
Skelettet, steget, munnen och räckvidden följer ramen. Omfånget följer det
som finns i bålen nu: den magra delen, fettet och fostret. Fettet ligger i
bålen, och det är en konvention. Ett fett djur bär alltså fettet på samma
skelett, och ett avmagrat djur blir smalare men inte kortare. Vid 2 kg:

| mått | värde | ur |
|---|---|---|
| bålens längd | 27,2 cm | 74 % av den magra volymen plus fettet, 1 000 kg/m³, proportionerna 1 : 0,40 : 0,36 |
| höftens höjd h | 14,5 cm | `0,104 · M^0,472` m, Pontzer 2007 (0380); före 0380 λ/2 = 20,8 cm |
| benets längd l | 20,8 cm | λ/2, med stödfasen 0,5·λ och svängningen ±30° |
| steget λ | 41,5 cm | Heglund & Taylor |
| benets segment | 8,1 cm bak, 7,2 cm fram | tre i sicksack, lodsumman l vid grundvinklarna; stående böjt till h |
| benets bredd vid höft och bog | 4,4 och 4,4 cm | 14 % av den magra volymen på fyra ben, profilen avsmalnande |
| huvudet | 8,8 × 5,3 cm | 7 % av den magra volymen; med vapnet 9,0 × 6,2 cm |
| halsen | 7,1 cm, Ø 3,1 cm | härledd ur betet (nedan), 3 % av den magra volymen; 12,0 cm före 0380 |
| munnen | 11 mm | Illius & Gordon |
| räckvidden r | 16,1 cm | `phenotype.rackvidd_m` |

### 4.4 Halsen följer benen — *Beslutat* (4 december, med förlagan)

Halsen är så lång att munnen når marken på räckvidden när djuret betar
med benen böjda till 80 % av h och huvudet pekande 65° nedåt. Båda vinklarna är konvention. Halsen är alltså inte en
egen proportion utan följer av benen, räckvidden och huvudet. Tidigare
var halsen 0,30 av bålen, och då måste djuret huka till 63 % av h för att
nå marken.

Ritningen visar:
- **Ståplatsen är bålens mitt.** Räckvidden räknas i modellen från djurets
  punkt, och i förlagan är den punkten bålens mitt. Räknad från framfoten
  hade djuret behövt huka till 30 %.
- **Räckvidden är kort mot kroppen.** Munnen når bara 2,5 cm framför
  bröstet, så halsen går nästan lodrätt ned när djuret betar (80° under
  vågrätt). `rackvidd_m` är svagt förankrad: 0,5 m vid 60 kg, efter
  getters foderplatser.
- **Djuret var högbent före 0380**, nära dvärgantilopernas byggnad, med
  höften på λ/2. Sedan 0380 står höften på Pontzers uppmätta höjd och benet
  böjt (4.3); katten på 4 kg har höften 22 cm i Pontzers tabell, och
  kurvan ger 20 cm.

### 4.5 Varianterna — *Förslag*

Ritade 4 december i `docs/djurens-varianter.svg`. Modellens drag ritas i båda ändar av sina spann, i samma skala:
- storleken: `M_target` 0,2–4,0 kg genetiskt, 1,4–3,0 kg i körningarna;
- hullet: avmagrad till fullt förråd vid `reserve_cap`:s tak;
- vapnet: `predation` 0–1;
- skelettet: askandelen `s`;
- ytterligheter med dragen i var sin ände samtidigt.

Därtill visas, som hypotes, ett ärftligt drag för benens längd. Det finns
inte i modellen.

| drag | spann | vad som syns |
|---|---|---|
| storleken | 0,2–4,0 kg | bålen 12,6–34,3 cm och h 9,2–26,5 cm. Formen är nästan densamma, eftersom benen växer med M^0,352 och bålen med M^⅓ |
| hullet | avmagrad (0,65 av toppen, 2 % fett) till 42 % fett | bålens höjd 0,77–1,33 av exemplets, med den våta massan 1,2–3,2 kg på samma ram. Det tydligaste draget vid samma storlek |
| vapnet | predation 0–1 | skallen 5,3 → 6,2 cm bred, nosen lika lång (nedan). Syns bara nära |
| skelettet | s 0,09–0,85 | mellanfoten 0,5–1,1 cm grov, låret 4,9–3,5 cm, eftersom volymen är fast. Syns bara nära |
| benen (hypotes) | × 0,6–1,3 | halsen 5,6–17,0 cm, alltså 0,45–0,63 av h |

### 4.6 Storleken ändrar knappt proportionerna — *Mätt* (räknat i förlagan)

Mellan 0,2 och 4 kg är halsen 0,55–0,59 av h. Mindre djur med kortare ben har alltså kortare hals, men
nästan i samma proportion. Den variation i form som modellen ger i dag
kommer ur hullet. Vapnet och skelettet ger detaljer som syns i
detaljnivån nära kameran. Skillnader i byggnad mellan lika tunga djur, som
korta ben och kort hals, kräver ett drag som modellen inte har (avsnitt 6).

### 4.7 Farten är inte ett eget drag i modellen — *Mätt* (läst i koden)

Travfarten är en funktion av massan (`phenotype.fardfart_m_min`), och
marschfarten likaså (`v_travel_ref · (M/2 kg)^0,2`, synens-axlar 10). Avmagring, skada och
terräng sänker farten, men de är tillstånd och inte byggnad.
`pheno.mobility` styr kursens persistens och inte farten. Ben och slankhet
ritade ur farten varierar därför i dag bara med massan: två lika tunga djur
får samma ben. Ska snabbheten skilja individer åt behöver modellen ett
ärftligt drag för rörelseapparaten, med verklig kostnad och nytta. Det hör
till avsnitt 6 och byggs inte för bildens skull.

### 4.8 Skallen och födan — *Förslag*

Användarens antagande (4 december) var att skallens form beror på födan.
Min första bedömning, att betare har lång nos och rovdjur kort, var fel. I
70 nu levande däggdjur har insektsätarna långa käkar, rovdjuren medellånga
till korta och växtätarna korta käkar. Skillnaden sitter i hävstängerna:
växtätarna har hög mekanisk fördel för både tuggmuskeln (masseter) och
tinningmuskeln (temporalis), och rovdjuren låg för tuggmuskeln och hög för
tinningmuskeln (Morales-García m.fl. 2021, `refs/moralesgarcia-2021.pdf`,
sammanfattningen). Förlagan gav därför rovdjuret en kortare nos utan
grund, och det är struket. Nosen är lika lång, och vapnets volym ger en
bredare skalle, som konvention. I modellen finns tre storheter för
huvudet:
- munnens bredd `8,6 · M^0,36` mm (Illius & Gordon 1987,
  `phenotype.munbredd_m`), 11 mm vid 2 kg;
- huvudets räckvidd från ståplatsen, `0,5 · (M/60 kg)^⅓` m
  (`phenotype.rackvidd_m`, svagt förankrad), 0,16 m vid 2 kg, som ger
  nosens och halsens längd;
- vapnet ur `predation` (metabolismen 11), som ger käke och skalle.

Födan i modellen är `diet`, från betare (0) till asätare (1). Den styr
smältningen men ingen kroppsdel. Att döda bytet är `predation`, inte
`diet`. Skallen kan alltså ritas ur munnen, räckvidden och vapnet, och
vapnet bär rovdjurets drag. `diet` ger ingen form förrän modellen ger
den en kropp.

## 5. Varför däggdjur skiljer sig — *Förslag*, underlag ur källorna

Lästa 4 december, i sammanfattningarna och Belyaev m.fl. i fulltext. Det
här är underlag för avsnitt 6, inte något som byggs för bildens skull.

- **Benens längd gäller transportkostnaden, inte toppfarten.** Den
  effektiva benlängden förklarade 98 % av variationen i rörelsens kostnad
  mellan arter av däggdjur, fåglar, reptiler och leddjur, och massan hade
  ingen egen verkan (Pontzer 2007, enligt sammanfattningen; pdf:en saknas).
  Benens proportioner förutsäger toppfarten svagt: hos 32 helt
  springande arter förklarar bakbenets längd 16 % av variationen, och
  kvoten mellanfot/lårben ingenting (Garland & Janis 1993,
  `refs/garland-1993.pdf`). Christiansen 2002 drar slutsatsen att djuren
  inte optimerar för toppfart, som de sällan använder, utan för rörelsens
  kostnad (sammanfattningen; pdf:en saknas). Modellen har redan
  transportkostnaden, `M^−0,316` efter Taylor 1982, och den hör till
  metabolismen. Ett ärftligt benlängdsdrag skulle alltså verka på
  kostnaden per meter och inte på farten.
- **Benens längd skalar som M^0,40** i 44 arter, och benens massa som
  M^1,0 (Kilbourne & Hoffman 2013, `refs/kilbourne-2013.pdf`,
  sammanfattningen). Förlagans h ∝ M^0,352 ligger mellan geometrisk
  likhet och Kilbourne & Hoffmans exponent.
- **Långa ben har ett pris.** Långa segment med måttliga hävarmar ger låg
  effektiv mekanisk fördel. Giraffen går med 0,34, under vad mindre
  däggdjur ger, och måste därför ta ut större muskelkraft per kilo
  kroppsvikt (Basu & Hutchinson 2021, `refs/basu-2021.pdf`, förtryck).
  Bland gnagare är det bara de grävande som byggt om de övre benen;
  övriga sätt att röra sig ryms i en generalists byggnad (Hedrick m.fl.
  2020, `refs/hedrick-2020.pdf`). Modellen har inget grävande och ingen
  muskelkraft per kilo, så priset för långa ben har ännu ingen plats i
  modellen.
- **Huvud och hals följer benen hos hovdjuren** (Belyaev m.fl. 2025,
  `refs/belyaev-2025.txt`). Hos partå- och uddatåiga hovdjur är huvudets
  och halsens sammanlagda längd ungefär lika med benens längd, omkring
  65 % respektive 85–95 % av bålens längd hos de stora växtätarna.
  Elefanten bryter sambandet med sin snabel: omkring 70 % mot 140 %. En
  kortare hals minskar momentet vid manken. Förlagan ger 77 % för huvud
  och hals och 90 % för bakbenet (80 % för frambenet) mot bålen, alltså
  i samma trakt. Förbehåll: källans djur är stora växtätare, och bålen
  mäts där som bröst-, länd- och korsryggens längd.

Därmed har halsen som följer benen stöd i källorna, liksom att benens
nytta är transportkostnaden. Vad långa ben kostar har ännu ingen
motsvarighet i modellen.

## 6. Benens längd som ärftligt drag — *Förslag* (4 december)

Om ett ärftligt drag för benens längd vid given massa (källor i
`refs/README.md` 13):

- **Nyttan:** lägre kostnad per meter. Den effektiva benlängden förklarar
  98 % av transportkostnadens variation (Pontzer 2007, sammanfattningen),
  medan farten bara förklaras till 16 % (Garland & Janis 1993). Därtill
  kommer räckvidden uppåt, eftersom halsen följer benen (Belyaev m.fl.
  2025; Wilkinson & Ruxton 2012: hos kamel, vadare och strutsfåglar var
  benen målet och halsen följde).
- **Hur mycket det väger:** förflyttningen är 3,5–4,8 % av djurens
  kostnader (`runs/p270-fauna`, fyra frön). Ett 20 % längre ben sparar
  omkring 0,7 % av energin. Garland 1983 (tabell 2) ger 1–2 % för
  växtätare och 3–5 % för rovdjur vid 0,1–1 kg.
- **Priset som går att härleda:** blodtrycket. Varje meter som huvudet
  hålls över hjärtat kräver 77 mmHg, och vänster kammare drar
  `4,08 · M^0,12` % av vilometabolismen, 4,5 % vid 2 kg (Seymour & Snelling
  2025, `refs/seymour-2025.txt`). Överslag, inte ur källan: 0,2 m över
  hjärtat kostar omkring 0,7 % av vilometabolismen, alltså samma
  storleksordning som vinsten. Höjd genom benen är billigare än höjd
  genom halsen, eftersom benen lyfter hjärtat (giraffen 16 % mot 21 %).
- **Priset som saknas:** långa ben ger låg effektiv mekanisk fördel och mer
  muskelkraft per kilo (Basu & Hutchinson 2021), och större tröghet i benet
  ger sämre acceleration och manöverförmåga (Kilbourne & Hoffman 2013).
  Ingetdera finns i modellen.

Draget byggs inte förrän det har ett pris. Ett drag med bara nytta
driver benen mot sin övre gräns.

## 7. Öppet — *Förslag*

- **`z_r`, hur högt munnen når**, behöver en källa (avsnitt 3).
- **De två vågräta räckvidderna** blir en när ätandet byggs (avsnitt 1).
- **Förlagans konventioner:** svängvinkeln ±30° som ger höftens höjd,
  betets huk till 0,8·h och huvudets −65°. Om små däggdjur går med böjda
  leder (Fischer m.fl. 2002, ingen åtkomst) är höjden lägre än benets
  längd.
- **Måtten in i `phenotype.py`** när modellen läser dem. I dag räknas
  höfthöjd, hals och bål bara i `djurets_forlaga.py`.
